//! Fixed public inputs. Compare the full multipart ETag as a transfer checksum
//! and the first 512 KiB SHA-256 against an independently recorded header.
//! No caller-supplied path, URL, executable or download credential is used.
use anyhow::{Context, Result, ensure};
use md5::Md5;
use sha2::{Digest,Sha256};
use std::{fs::{self,File},io::{Read,Write},path::{Path,PathBuf},
          time::{Duration,Instant,SystemTime,UNIX_EPOCH}};
const ROOT:&str="/runpod-volume/weights/fastwan-rs";
const BASE:&str="https://weights.fastwan.dev/v1";
const MIB:u64=1024*1024;
pub struct Asset{
    pub id:&'static str, pub file:&'static str, pub quant:&'static str, pub causal:bool,
    size:u64, etag:&'static str, part:u64, head:&'static str,
}
pub const MODELS:[Asset;6]=[
Asset{id:"fastwan-int4",file:"fastwan-1.3b-f4.safetensors",quant:"int4-hqq-g64",causal:false,
 size:877080928,part:64*MIB,etag:"da5d2b69f7f13759e90521f5164c652b-14",head:"1569f25cca6fecd447b44abe760673cc867b27e1eea8e70dec65d60751953389"},
Asset{id:"fastwan",file:"fastwan-1.3b-f16.safetensors",quant:"native",causal:false,
 size:2979733280,part:64*MIB,etag:"8d784dad59836322468789aa433a7600-45",head:"83b84d32a937ebfb4fb50be62575a99b7c59c3c51d0c024d9225982a7c4e0568"},
Asset{id:"fastwan-int8",file:"fastwan-1.3b-i8.safetensors",quant:"int8",causal:false,
 size:1562717184,part:64*MIB,etag:"b3e19a53c529be9c536616a4412bad49-24",head:"a726f795fce041adc8c8b5c8ee935399fcb82fb7c8922a4fb9c5e03d0ad9504b"},
Asset{id:"self-forcing",file:"self-forcing-1.3b-f16.safetensors",quant:"native",causal:true,
 size:2838076944,part:8*MIB,etag:"0b5c3f29c752bfe4c50dcd47ab6f5908-339",head:"5d6cec81fd31104ca77352cc4fe40f9a1ef4890c8aa713a689ef4216cfccbcdc"},
Asset{id:"self-forcing-int8",file:"self-forcing-1.3b-i8.safetensors",quant:"int8",causal:true,
 size:1489624408,part:64*MIB,etag:"6d175ed477c100b432e5fcb460edc8e8-23",head:"5f05a63b1ab2767db024e198cb13156edfb926fdc1bb4de45f142ea86fd67405"},
Asset{id:"self-forcing-int4",file:"self-forcing-1.3b-f4.safetensors",quant:"int4-hqq-g64",causal:true,
 size:837162584,part:8*MIB,etag:"30e6a71cafe9ccaff5446f0d88ac983d-100",head:"ad72c8200842a8afc387bc6b1317019ffb04913b085f99f689532334bb9459d6"},
];
pub const DECODER:Asset=Asset{id:"tae",file:"taew2_1.safetensors",quant:"",causal:false,
 size:22642902,part:0*MIB,etag:"91e18afb5c652162ac406abf5184c9e8",head:"2a6698181f5a5dd5aed58d1d625293a9a9f91d20add9e7e50581ab9e805f3fde"};

fn verify(path:&Path,a:&Asset)->Result<()> {
    let md=fs::symlink_metadata(path)?;
    ensure!(md.is_file() && md.len()==a.size,"bad model type or length");
    let mut f=File::open(path)?;
    let mut head=vec![0u8;512*1024];
    f.read_exact(&mut head)?;
    ensure!(format!("{:x}",Sha256::digest(head))==a.head,"wrong model header");
    use std::io::Seek;
    f.rewind()?;
    if a.part==0 {
        let mut hash=Sha256::new();
        std::io::copy(&mut f,&mut hash)?;
        ensure!(format!("{:x}",hash.finalize())=="04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f","wrong TAE digest");
    } else {
        let mut total=Md5::new();
        let mut n=0;
        loop {
            let mut part=Md5::new();
            let len=std::io::copy(&mut (&mut f).take(a.part),&mut part)?;
            if len==0 {break}
            total.update(part.finalize());
            n+=1;
        }
        ensure!(format!("{:x}-{n}",total.finalize())==a.etag,"multipart digest mismatch");
    }
    Ok(())
}

struct Partial(PathBuf);
impl Drop for Partial { fn drop(&mut self){let _=fs::remove_file(&self.0);} }

fn fetch(path:&Path,a:&Asset,start:Instant)->Result<()> {
    let tmp=path.with_extension(format!("{}.{}.partial",std::process::id(),SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()));
    let mut file=File::create_new(&tmp)?;
    let temp=Partial(tmp);
    let http=ureq::AgentBuilder::new().redirects(0).timeout_connect(Duration::from_secs(12)).build();
    let mut retries=2;
    for begin in (0..a.size).step_by((64*MIB) as usize) {
        let end=(begin+64*MIB).min(a.size)-1;
        let mut read_chunk=||->Result<()> {
            let left=Duration::from_secs(230).checked_sub(start.elapsed()).context("cold download timeout")?;
            let res=http.get(&format!("{BASE}/{}",a.file))
                .set("Range",&format!("bytes={begin}-{end}"))
                .set("Accept-Encoding","identity")
                .timeout(left.min(Duration::from_secs(45))).call()?;
            let expected=format!("bytes {begin}-{end}/{}",a.size);
            ensure!(res.status()==206 && res.header("Content-Range")==Some(expected.as_str()),"unexpected weight range");
            ensure!(res.header("ETag").map(|v|v.trim_matches('"'))==Some(a.etag),"unexpected object version");
            use std::io::{Seek,SeekFrom};
            file.seek(SeekFrom::Start(begin))?;
            let count=std::io::copy(&mut res.into_reader().take(end-begin+2),&mut file)?;
            ensure!(count==end-begin+1,"short or oversized model response");
            Ok(())
        };
        loop {
            match read_chunk() {
                Ok(())=>break,
                Err(_) if retries>0=>{retries-=1;std::thread::sleep(Duration::from_millis(250));}
                Err(e)=>return Err(e),
            }
        }
    }
    file.flush()?;
    file.sync_all()?;
    drop(file);
    verify(&temp.0,a)?;
    publish(&temp.0,path,a)
}

// Same-directory hard link is atomic and never replaces an existing file.
// On a racing creation, verify the winner. Fail closed if unsupported.
fn publish(tmp:&Path,path:&Path,a:&Asset)->Result<()>{
    match fs::hard_link(tmp,path) {
        Ok(())=>Ok(()),
        Err(err) if err.kind()==std::io::ErrorKind::AlreadyExists=>verify(path,a),
        Err(err)=>Err(err.into())
    }
}

pub fn prepare(asset:&'static Asset)->Result<PathBuf> {
    let start=Instant::now();
    let root=Path::new(ROOT);
    fs::create_dir_all(root)?;
    ensure!(root.canonicalize()?==root,"unexpected volume path");
    for a in [&DECODER,asset] {
        let path=root.join(a.file);
        if path.try_exists()? {verify(&path,a)?} else {fetch(&path,a,start)?}
    }
    Ok(root.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_inventory_and_never_clobbers() {
        let dir=super::super::Scratch::create(&std::env::temp_dir()).unwrap();
        let path=dir.0.join("existing");
        let tmp=dir.0.join("tmp");
        fs::write(&tmp,b"new").unwrap();
        fs::write(&path,b"old").unwrap();
        assert!(publish(&tmp,&path,&DECODER).is_err());
        assert_eq!(fs::read(path).unwrap(),b"old");
        for a in &MODELS {
            let expected=a.etag.split_once('-').unwrap().1.parse::<u64>().unwrap();
            assert_eq!(a.size.div_ceil(a.part),expected);
            assert_eq!(a.head.len(),64);
        }
        if let Some(path)=std::env::var_os("GIA_TEST_TAE") {
            verify(Path::new(&path),&DECODER).unwrap();
        }
    }
}

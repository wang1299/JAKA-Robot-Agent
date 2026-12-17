// CPU reference renderer for the degree-zero PLY exported by InfiniSplat v3.
// Compile with g++ -O3 -std=c++17 -fopenmp -I/usr/include/eigen3 render_splats.cpp -o render_splats
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace Eigen;
using namespace std;
struct Splat {Vector3f mean, rgb; Matrix3f cov; float alpha;};
struct Pixel {float x,y,z,xx,xy,yy,r; int id;};
int main(int argc,char** argv) {
    if(argc!=3)return 1;
    ifstream file(argv[1],ios::binary);
    string line;
    int n=0,fields=0;
    bool binary=false;
    const vector<string> expected={"x","y","z","nx","ny","nz","f_dc_0","f_dc_1","f_dc_2","opacity",
                                     "scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"};
    while(getline(file,line) && line!="end_header"){
        if(line=="format binary_little_endian 1.0")binary=true;
        if(line.find("element vertex ")==0)n=stoi(line.substr(15));
        if(line.find("property ")==0){
            if(fields>=17 || line!="property float "+expected[fields++])return 2;
        }
    }
    if(!binary || n<=0 || fields!=17)return 3;
    vector<Splat> splats;
    splats.reserve(n);
    for(int j=0;j<n;j++){
        float a[17];
        if(!file.read((char*)a,sizeof a))return 4;
        Splat g;
        g.mean=Vector3f(a[0],a[1],a[2]);
        g.rgb=(Vector3f(a[6],a[7],a[8])*0.2820947918f+Vector3f::Constant(.5f)).cwiseMax(0).cwiseMin(1);
        g.alpha=1.f/(1+exp(-a[9]));
        Matrix3f R=Quaternionf(a[13],a[14],a[15],a[16]).normalized().toRotationMatrix();
        g.cov=R*Vector3f(exp(2*a[10]),exp(2*a[11]),exp(2*a[12])).asDiagonal()*R.transpose();
        if(g.cov.allFinite() && g.mean.allFinite() && g.rgb.allFinite() && g.alpha>0)splats.push_back(g);
    }
    ifstream cameras(argv[2]);
    string name;
    int w,h;
    float fx,fy,cx,cy,nearPlane,ceiling,bg;
    const int block=24;
    while(cameras>>name>>w>>h>>fx>>fy>>cx>>cy>>nearPlane>>ceiling>>bg){
        Matrix3f R;
        Vector3f eye;
        for(int i=0;i<3;i++){
            for(int j=0;j<3;j++)cameras>>R(j,i);
            cameras>>eye[i];
        }
        int cols=(w+block-1)/block, rows=(h+block-1)/block;
        vector<vector<Pixel>> bins(rows*cols);
        for(int j=0;j<(int)splats.size();j++){
            const Splat &s=splats[j];
            if(s.mean.z()>ceiling)continue;
            Vector3f p=R*(s.mean-eye);
            float z=p.z();
            if(z<=nearPlane)continue;
            float x=p.x()/z,y=p.y()/z,u=x*fx+cx,v=y*fy+cy;
            if(u<-w*.25f || v<-h*.25f || u>w*1.25f || v>h*1.25f)continue;
            Matrix<float,2,3> J;
            J<<fx/z,0,-x*fx/z,0,fy/z,-y*fy/z;
            Matrix<float,2,3> P=J*R;
            Matrix2f C=P*s.cov*P.transpose()+.3f*Matrix2f::Identity();
            if(!C.allFinite() || C.determinant()<=0)continue;
            float radius=min(200.f,ceil(3.f*sqrt(C.trace())));
            if(u+radius<0 || u-radius>=w || v+radius<0 || v-radius>=h)continue;
            Matrix2f inv=C.inverse();
            Pixel q{u,v,z,inv(0,0),inv(0,1),inv(1,1),radius,j};
            for(int b=max(0,int(v-radius)/block);b<=min(rows-1,int(v+radius)/block);b++)
                for(int a=max(0,int(u-radius)/block);a<=min(cols-1,int(u+radius)/block);a++)
                    bins[b*cols+a].push_back(q);
        }
        vector<unsigned char> bytes(w*h*3);
        #pragma omp parallel for schedule(dynamic,4)
        for(int i=0;i<(int)bins.size();i++){
            auto &bin=bins[i];
            sort(bin.begin(),bin.end(),[](auto &a,auto &b){return a.z<b.z;});
            int x0=i%cols*block,y0=i/cols*block;
            Vector3f rgb[block*block];float trans[block*block];
            for(int j=0;j<block*block;j++){rgb[j].setZero();trans[j]=1;}
            for(const auto &q:bin){
                const auto &s=splats[q.id];
                for(int b=max(y0,int(q.y-q.r));b<min(y0+block,int(q.y+q.r+1));b++)
                    for(int a=max(x0,int(q.x-q.r));a<min(x0+block,int(q.x+q.r+1));a++){
                        int k=(b-y0)*block+a-x0;
                        if(trans[k]<.001f)continue;
                        float dx=a+.5f-q.x,dy=b+.5f-q.y;
                        float r2=dx*dx*q.xx+2*dx*dy*q.xy+dy*dy*q.yy;
                        if(r2>11.f)continue;
                        float alpha=min(.99f,s.alpha*exp(-.5f*r2));
                        if(alpha<.0039f)continue;
                        rgb[k]+=s.rgb*(trans[k]*alpha);
                        trans[k]*=1-alpha;
                    }
            }
            for(int b=y0;b<min(y0+block,h);b++)for(int a=x0;a<min(x0+block,w);a++){
                int k=(b-y0)*block+a-x0;
                for(int c=0;c<3;c++)bytes[3*(b*w+a)+c]=(unsigned char)clamp(255.f*(rgb[k][c]+trans[k]*bg)+.5f,0.f,255.f);
            }
        }
        ofstream img(name+".ppm",ios::binary);
        img<<"P6\n"<<w<<" "<<h<<"\n255\n";
        img.write((char*)bytes.data(),bytes.size());
        if(!img)return 5;
        cout<<name<<" "<<splats.size()<<endl;
    }
}
